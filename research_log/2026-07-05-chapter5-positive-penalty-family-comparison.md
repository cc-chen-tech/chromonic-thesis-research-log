# Chapter 5 Positive Nematic Penalty Family Comparison

## Question

The screened crowding scan showed that large screening lengths reduce the
high-order curvature residual by becoming nearly linear over the finite length
range. This note compares three sign-correct positive nematic penalty families
on the same Chapter 5 low-order coexistence target:

```text
linear       Delta mu_l^N = a l
screened     Delta mu_l^N = a (1 - exp[-l / l_s])
surface-like Delta mu_l^N = a l^p, 0 < p < 1
```

For each family, the amplitude is refit so the affine linear coefficient equals
the measured target:

```text
k = 6.61668225711e-4
```

The comparison score is the remaining non-affine curvature after removing the
constant gauge.

## Command

```bash
PYTHONPATH=src python3 scripts/scan_chapter5_positive_penalty_families.py
```

## Output

```text
chapter5_positive_nematic_penalty_family_scan
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
d_rho=4.56936668591
target_linear_shift=0.000661668225711

kind	shape_parameter_name	shape_parameter	amplitude	raw_constant	raw_linear	curvature_residual	corrected_constant	corrected_linear	max_corrected_residual
linear_nematic_penalty	none	nan	0.000661668225711	-1.1652568362e-18	0.000661668225711	1.30104260698e-18	-1.36593651609e-12	4.58700919147e-20	1.37052305269e-12
screened_nematic_penalty	screening_length	4	0.0108446500299	0.0035203897334	0.000661668225711	0.00178322986463	-1.36593635852e-12	3.30590177632e-19	0.00178322986599
screened_nematic_penalty	screening_length	16	0.0156745900457	0.000687508154701	0.000661668225711	0.000399500977888	-1.3659360759e-12	2.2652439395e-19	0.000399500979252
screened_nematic_penalty	screening_length	64	0.0468330902462	0.000160501636746	0.000661668225711	9.60900975935e-05	-1.36593523012e-12	2.1508797717e-20	9.60900989577e-05
surface_nematic_penalty	exponent	0.5	0.00309151634365	0.0032344711771	0.000661668225711	0.000804623059164	-1.36593720454e-12	1.35436932268e-19	0.000804623060529
surface_nematic_penalty	exponent	0.75	0.00136042332928	0.00106540568253	0.000661668225711	0.000366650578958	-1.36593803407e-12	8.8394193878e-20	0.000366650580323

best
kind=linear_nematic_penalty
shape_parameter_name=none
shape_parameter=nan
amplitude=0.000661668225711
curvature_residual=1.30104260698e-18
```

## Interpretation

The linear penalty is the exact finite low-order closure, up to roundoff:

```text
max_corrected_residual ~= 1.37e-12
```

This is a numerical closure baseline, not a physical mechanism. It says that
the current low-order I-N residual needs a positive nematic chemical-potential
penalty proportional to aggregate length.

Among the two physically motivated shape families tested here, the best
screened candidate remains `l_s = 64`:

```text
screened l_s = 64 curvature residual = 9.61e-5
```

The sublinear surface-like shapes have larger residuals on this branch point:

```text
p = 0.75 curvature residual = 3.67e-4
p = 0.50 curvature residual = 8.05e-4
```

The ranking is therefore:

```text
linear surrogate       best numerical closure
large-l_s screened     closest tested positive physical candidate
surface-like sublinear poorer closure at tested exponents
```

## Boundary

This comparison does not solve physical calibration. It does narrow the theory
target:

```text
Any proposed solvent, counterion, crowding, or effective-stacking mechanism
must generate a positive nematic length penalty whose finite-length projection
is close to +k l and whose residual curvature is acceptably small.
```

The next mathematical step is to make this correction switchable inside the
Chapter 5 coexistence root, then continue from a single branch point to a
binodal/fractionation calculation. The next physical step is to derive or fit a
mechanism that explains why the correction is nearly linear over `1 <= l <= 12`.
