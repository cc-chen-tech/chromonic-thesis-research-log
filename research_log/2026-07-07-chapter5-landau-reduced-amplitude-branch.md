# Chapter 5 Landau Reduced Amplitude Branch

## Purpose

The derivative tensor gives the leading divided Landau coefficient,

```text
epsilon ~= b1 A.
```

This note checks the next step without using the old fixed-density modal
continuation as the primary object. Instead, fix the critical amplitude

```text
c2 = A
```

and solve the full projected Chapter 5 residual for

```text
c0, c4, c6, beta lambda_1, epsilon.
```

This is a Lyapunov-Schmidt-style reduced branch:

```text
A fixed
  -> stable modes slaved
  -> epsilon solved
  -> epsilon(A) fitted to b1 A + b2 A^2.
```

## Command

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_reduced_amplitude_branch.py
```

## Output

```text
chapter5_landau_reduced_amplitude_branch
critical_d_rho=3.80780557159
converged=True
max_abs_residual=4.89386309255e-13
landau_residual_coefficients=3.69292125142,-6.20267972571
intercept_augmented_landau_coefficients=0.000263229485754,3.48469272652,23.8936445737
intercept_augmented_quadratic_coefficient=23.8936445737
intercept_augmented_quadratic_status=finite_amplitude_window_changes_quadratic_fit
derivative_linear_coefficient=3.62714510977
derivative_to_fit_linear_relative_error=0.0178114119351
max_abs_derivative_linear_residual=0.000213552096425
quadratic_coefficient_target=-6.20267972571
quadratic_coefficient_status=reduced_branch_target_not_third_derivative_tensor
available_quadratic_derivative_terms=R_AAA,R_Aepsilon_stable_slaving,epsilon_derivative_of_second_order_slaving,adjoint_projection,cubic_adjoint_projection_ladder,b2_lyapunov_schmidt_assembly_ladder,explicit_cubic_tensor_split,stable_cubic_residual_vector,third_order_stable_slaving_projection_leak
required_quadratic_derivative_terms=mixed_derivative_b2_formula_audit
cubic_path_status=precision_limited_path_estimate
refined_derivative_quadratic_relative_error=-0.0130953833728
refined_quadratic_coefficient_status=window_fit_matches_reduced_branch_not_final_proof
corrected_derivative_quadratic_coefficient=6.15951262315
corrected_derivative_quadratic_relative_error=1.99304057206
corrected_cubic_projection_mean=-0.940008217773
required_cubic_projection_for_quadratic_target=-6.13962087866
missing_cubic_projection_for_quadratic_target=-5.19961266089
third_order_stable_projection_b2_shift=3.62606729374e-11
second_order_epsilon_slaving_cubic_projection=-1.05927355358e-12
same_order_stable_linear_cubic_projection=1.41921841795e-11
remaining_cubic_projection_after_stable_linear_audit=-5.1996126609
same_order_stable_linear_audit_status=stable_linear_projection_terms_do_not_close_b2_gap
b2_formula_audit_status=corrected_cubic_requires_mixed_derivative_formula_audit
cubic_path_tensor_estimates=854.208385702,39.9687288833,9.92617299308,6.44272303199
cubic_path_fit_estimates=722.656102396,-7.01422944024,-14.4353609525,-5.73804394078
max_relative_landau_fit_error=0.089888253992

fixed_p2_amplitude  reduced_distance  derivative_linear derivative_residual landau_fit      fit_residual       max_abs_residual
0.0005              0.00202712465131  0.00181357255488  -0.000213552096425 0.00184490995578 -0.00018221469553  2.6645352591e-15
0.0014              0.00515634186228  0.00507800315367  -7.83387086113e-05 0.00515793249972  1.59063744048e-06 4.88498130835e-15
0.0027              0.00986565359749  0.00979329179637  -7.23618011196e-05 0.00992566984363  6.0016246143e-05  3.06421554797e-14
0.0054              0.0197744533964   0.0195865835927   -0.000187869803613 0.0197609046169  -1.35487794885e-05 4.89386309255e-13
```

## Interpretation

The fixed-amplitude reduced solve gives

```text
epsilon ~= 3.69292125142 A - 6.20267972571 A^2.
```

This no-intercept fit is not yet a robust asymptotic `b2` target. On the same
four amplitudes, an intercept-augmented fit gives

```text
epsilon ~= 0.000263229486 + 3.48469272652 A + 23.8936445737 A^2.
```

The quadratic coefficient changes sign and magnitude, so the previous
`b2 = -6.20267972571` should be treated as a finite-window no-intercept
diagnostic, not as the final reduced-branch truth. The next reduced-branch
step must therefore use smaller amplitudes or an intercept/window-stability
scan before using any branch-fitted `b2` as the target for tensor assembly.

The older fixed-density branch fit gave

```text
epsilon ~= 3.69350441612 A - 6.19029785676 A^2.
```

These agree at the level needed for a local Chapter 5 Landau closure. The
important improvement is diagnostic: the derivative-tensor `b1` differs from
the fixed-amplitude branch coefficient by `1.781%`, and its purely linear
prediction has maximum absolute residual `2.1355e-4`. Adding the fitted
quadratic term lowers the residual pattern but still leaves `b2` as a
reduced-residual coefficient, not yet a third-derivative tensor coefficient.
The executable status is therefore
`reduced_branch_target_not_third_derivative_tensor`. The available derivative
pieces now include `R_AAA`, the `R_Aepsilon` stable slaving block, the epsilon
derivative of second-order slaving, the adjoint projection, and a direct
cubic adjoint-projection ladder. The derivative diagnostic also now assembles
a first Lyapunov-Schmidt `b2` ladder using `L2`, `B1`, and that cubic
projection; its medium-amplitude window fit gives
`b2_refined = -6.28390619466`, differing from the reduced-branch target by
`-1.31%`. This is not a final asymptotic proof, but it is the first
derivative-tensor `b2` estimate that quantitatively matches the local branch.
The linear-leak-corrected formula audit changes the interpretation. The
corrected cubic mean is only `-0.940008217773`, which gives a wrong-sign
assembled `b2 = +6.15951262315`. To match the reduced-branch target
`b2 = -6.20267972571`, the scalar Landau equation would need cubic projection
`-6.13962087866`, leaving a missing cubic contribution
`-5.19961266089`. The simple third-order stable projection contribution
`-P J z3 / L1` shifts `b2` by only `3.63e-11`, so the missing term is not the
direct adjoint projection of `J z3`. The same-order stable-linear audit also
rules out `P J (b1 dy20/depsilon)`: its cubic projection is
`-1.06e-12`, and the combined stable-linear projection from `z3` plus
`b1 dy20/depsilon` is only `1.42e-11`. The remaining cubic gap is therefore
still `-5.1996126609`. The remaining required work is now the mixed-derivative
formula audit: identify the actual third-order tensor contractions that are
not present in the corrected path projection.
The corrected cubic path itself is internally consistent: the explicit tensor
split gives

```text
P D2R[e,y20] = 1.21981165695
P D3R[e,e,e] / 6 = -2.16135269397
C0_split = -0.94154103702
```

which differs from the corrected cubic path mean `-0.940008217773` by only
`-0.00153281925`. Therefore the problem is not that the local `C0` path
projection failed to include `D2[e,y20]`; it is that the current scalar
Lyapunov-Schmidt `b2` assembly is still missing another mixed contraction.
The new cubic path ledger shows why this is not yet a tensor-derived `b2`:
using `b1_tensor` gives positive largest-amplitude path estimate `6.4427`,
while using the reduced-branch `b1_fit` gives a largest-amplitude estimate
`-5.7380`, close to but not identical with the target `-6.2027`; the smaller
amplitudes are visibly precision-limited. This path estimate is therefore a
diagnostic guardrail, not the final cubic assembly.
The critical amplitude is now the parameter and
`c0,c4,c6,beta lambda_1,epsilon` are solved variables, so this is the correct
local object for deriving the next tensor formula.

This still is not a full closed-form `H(theta)`. It is a local analytic/numeric
normal form for the single-phase nematic branch near the `P2` instability. The
next open theory step is to assemble the final adjoint-projected cubic
coefficient from the already computed tensor pieces, then feed that seed into
the length-resolved I-N common-tangent solver and remove any phenomenological
`k_N` channel by deriving it from solvent, counterion, crowding, or
finite-density physics.
