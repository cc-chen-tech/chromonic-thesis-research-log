# Chapter 5 Screened Crowding Penalty Scan

## Question

The first screened crowding penalty used `l_s = 4` and had the right low-order
sign, but its high-order curvature residual was large. This note scans the
screening length:

```text
Delta mu_l^N = a (1 - exp[-l / l_s])
```

with the amplitude `a` refit at each `l_s` so that the affine linear coefficient
stays equal to the measured target:

```text
k = 6.61668225711e-4
```

## Command

```bash
PYTHONPATH=src python3 scripts/scan_chapter5_screened_crowding_penalty.py
```

## Output

```text
chapter5_screened_crowding_penalty_scan
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
d_rho=4.56936668591
target_linear_shift=0.000661668225711

screening_length	amplitude	raw_constant	raw_linear	curvature_residual	corrected_constant	corrected_linear	max_corrected_residual
2	0.0154284314335	0.00915059763292	0.000661668225711	0.00374165112082	-1.36594027289e-12	2.41527696754e-20	0.00374165112218
4	0.0108446500299	0.0035203897334	0.000661668225711	0.00178322986463	-1.36593635852e-12	3.30590177632e-19	0.00178322986599
8	0.0112915242309	0.00150054023585	0.000661668225711	0.000835419389888	-1.3659356085e-12	1.19871081642e-19	0.000835419391252
16	0.0156745900457	0.000687508154701	0.000661668225711	0.000399500977888	-1.3659360759e-12	2.2652439395e-19	0.000399500979252
32	0.0258526464419	0.00032849932703	0.000661668225711	0.000194765241499	-1.36593587896e-12	2.56601133542e-19	0.000194765242863
64	0.0468330902462	0.000160501636746	0.000661668225711	9.60900975935e-05	-1.36593523012e-12	2.1508797717e-20	9.60900989577e-05

best
screening_length=64
amplitude=0.0468330902462
curvature_residual=9.60900975935e-05
```

## Interpretation

Increasing the screening length makes the screened penalty more nearly linear
over the finite length range `1 <= l <= 12`. The curvature residual decreases
monotonically across the tested grid:

```text
l_s = 4:  1.78e-3
l_s = 16: 4.00e-4
l_s = 64: 9.61e-5
```

This is the first sign-correct family that both matches the required positive
low-order slope and can reduce high-order curvature below the previous
Parsons-Lee quadratic diagnostic at this branch point.

The tradeoff is physical interpretation. Large `l_s` means the screened term is
almost linear on the current finite cutoff, so the model is approaching the
named length-penalty surrogate:

```text
Delta mu_l^N ~= k l
```

Thus the scan improves the numerical closure but does not by itself calibrate a
real solvent/counterion/crowding mechanism.

## Next Step

Compare three positive penalty families on the same target:

```text
linear       +a l
screened     +a (1 - exp[-l / l_s])
surface-like +a l^p, 0 < p < 1
```

The goal is to separate:

```text
best numerical closure shape
physically plausible solvent/counterion/crowding interpretation
calibration parameters that would need experimental or simulation data
```
