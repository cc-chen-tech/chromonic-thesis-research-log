# Chapter 5 Positive Penalty Switch

## Question

The previous family comparison evaluated positive nematic penalties as an
external residual post-processing step. This note moves the same correction
families into the Chapter 5 I-N residual interface itself, so the coexistence
diagnostic can switch among:

```text
linear
screened
surface
```

The goal is not yet a full binodal. It is the next closure step: a correction
shape can now be applied inside the length-resolved chemical-potential residual
instead of being added only in a script.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_positive_penalty_switch.py
```

## Output

```text
chapter5_positive_penalty_switch
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
d_rho=4.56936668591
target_linear_shift=0.000661668225711

kind	shape_parameter_name	shape_parameter	low_order_converged	corrected_constant	corrected_linear	max_corrected_residual
linear_nematic_penalty	none	nan	True	-1.36593651609e-12	4.58700919147e-20	1.37052305269e-12
screened_nematic_penalty	screening_length	64	True	-1.36593523012e-12	2.1508797717e-20	9.60900989577e-05
surface_nematic_penalty	exponent	0.75	True	-1.36593803407e-12	8.8394193878e-20	0.000366650580323
```

## Interpretation

The switch confirms the separation between low-order closure and full
length-resolved closure:

```text
linear  : low-order projection closed and full residual closed to roundoff
screened: low-order projection closed but non-affine residual remains 9.61e-5
surface : low-order projection closed but non-affine residual remains 3.67e-4
```

This matters because a future binodal/fractionation solve should not be wired
to a hard-coded linear shift. It should accept a named correction family and
then report both:

```text
constant/linear moment closure
remaining length-resolved curvature residual
```

## Boundary

The linear switch is still a surrogate. It is useful as the exact numerical
closure target and as a regression check for the coexistence residual, but it
does not derive the physical origin of the required positive nematic length
penalty.

The next step is to continue the switched diagnostic across several branch
points or total concentrations, then observe how the residual curvature affects
coexisting mean length and fractionation trends.
