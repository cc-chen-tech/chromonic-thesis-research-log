# Chapter 5 Landau b2 Refinement Scan

## Question

The previous derivative-tensor diagnostic produced a medium-window estimate

```text
b2_refined = -6.28390619466
```

against the reduced-branch target

```text
b2_branch = -6.20267972571.
```

The open question is whether this is a stable derivative-tensor coefficient or
only a window/grid artifact.

## Executable check

```bash
PYTHONPATH=src:. python scripts/check_chapter5_landau_b2_refinement_scan.py
```

Output:

```text
chapter5_landau_b2_refinement_scan
target_grid_points=56
reduced_branch_b2_target=-6.20267972571
refined_b2_values=-19.4953885716,-26.2272277853,-6.28390619466,-9.54861498368,-1.79438757177,-3.88077132956
relative_errors=2.14305903798,3.22837046971,0.0130953833728,0.539433826335,0.710707685853,0.374339559486
min_refined_b2=-26.2272277853
max_refined_b2=-1.79438757177
max_abs_relative_error=3.22837046971
refinement_status=window_grid_step_sensitive_but_branch_matched
best_point=grid=56,step=2e-05,window=0.0014..0.0032,b2=-6.28390619466,relative_error=0.0130953833728

grid_points finite_difference_step fit_window      refined_C0       refined_b2       relative_error   cubic_fit_residual
40          2e-05                  0.0014..0.0032 -11.7306521031   -19.4953885716   2.14305903798    0.650566519961
40          2e-05                  0.0012..0.003  -14.5621262493   -26.2272277853   3.22837046971    1.12943481572
56          2e-05                  0.0014..0.0032 -6.17378522139   -6.28390619466   0.0130953833728  0.315499773282
56          2e-05                  0.0012..0.003  -7.54694142819   -9.54861498368   0.539433826335   0.547732508584
72          2e-05                  0.0014..0.0032 -4.28527550525   -1.79438757177   0.710707685853   0.201626518316
72          2e-05                  0.0012..0.003  -5.16281879009   -3.88077132956   0.374339559486   0.350039551715
```

## Interpretation

This is genuine progress but not final closure. The 56-point grid with the
medium window `A = 0.0014...0.0032` gives a derivative-tensor `b2` within
`1.31%` of the reduced nonlinear branch target. That is the first quantitative
match between the Lyapunov-Schmidt tensor assembly and the fixed-amplitude
branch coefficient.

However, the result is not grid/window stable. The 40-point grid gives much
more negative values, the alternate window on the 56-point grid shifts the
coefficient to `-9.5486`, and the 72-point grid drifts to `-1.7944` or
`-3.8808` against the same canonical 56-point target. Therefore the current
status is:

```text
branch-matched derivative b2: yes, on the 56-point medium window
grid/window independent b2: no, and high-grid drift is visible
usable as final coefficient: not yet
```

The next theory-first step is to improve the projection accuracy: either raise
the angular grid, derive a less cancellation-prone expression for the cubic
coefficient, or use a Richardson/window extrapolation that is demonstrably
stable. Only then should this `b2` be promoted from diagnostic evidence to a
coefficient in the Chapter 5 near-critical binodal.

## Linear-leak correction

The next derivative-tensor check identifies a concrete source of the unstable
cubic ladder. The raw estimate

```text
C_raw(A) = P[R(+A) - R(-A)] / (2 A^3)
```

contains a linear leakage term `L0/A^2` because the projected critical
Jacobian coefficient is small but not exactly zero:

```text
L0 = -7.30080735008e-06
L0/A^2 = -29.2032294003,-11.4075114845,-7.30080735008,-3.72490170922
```

Subtracting this term changes the cubic ladder from

```text
-30.1412998462,-12.3476964326,-8.24148162394,-4.66600491249
```

to

```text
-0.938070445879,-0.940184948083,-0.940674273859,-0.941103203272
```

with spread only `0.00303`. This is a real numerical improvement: the raw
cubic instability was mostly a cancellation artifact.

But it also exposes a theory gap. If this corrected cubic coefficient is put
into the current assembled `b2` formula, it gives

```text
b2_corrected = +6.15951262315
```

which has the wrong sign relative to the reduced-branch target
`-6.20267972571`. Therefore the earlier branch-matching
`b2_refined = -6.28390619466` cannot be treated as the final tensor
coefficient; it was relying on the uncorrected linear leakage. The next step
is no longer just grid refinement. It is to rederive the cubic
Lyapunov-Schmidt assembly and identify the missing third-order stable-slaving
or projection terms.

## Stable cubic residual

The derivative tensor diagnostic now exposes that missing object directly. On
the corrected path `x0 +/- A e2 + A^2 y20`, subtracting the finite critical
linear leakage gives the averaged stable cubic residual

```text
corrected_stable_cubic_residual_vector=
3.7292759363,0,-0.947028566615,-0.285627010745,-11.7512815205
```

Solving the stable block for the third-order slaving correction gives

```text
third_order_stable_slaving_vector=
-2.39228020867,0,1.08232886534,0.297239587975,3.56700049786
third_order_stable_slaving_residual_norm=4.4408920985e-16
third_order_stable_projection_leak=1.52514577331e-11
```

So the next mathematical target is sharper than before: the `b2` formula must
be re-audited with this `z3` stable correction and the already-computed
`dy20/depsilon`, rather than trying to promote the window-fitted cubic
coefficient.

## Scalar b2 formula audit

Using the no-intercept reduced-branch target `b2 = -6.20267972571` in the divided scalar
Landau equation

```text
L1 b2 + 0.5 L2 b1^2 + B1 b1 + C = 0
```

requires

```text
required_cubic_projection_for_quadratic_target=-6.13962087866
corrected_cubic_projection_mean=-0.940008217773
missing_cubic_projection_for_quadratic_target=-5.19961266089
```

The direct stable-slaving projection contribution is negligible:

```text
third_order_stable_projection_b2_shift=3.62606729374e-11
second_order_epsilon_slaving_cubic_projection=-1.05927355358e-12
same_order_stable_linear_cubic_projection=1.41921841795e-11
remaining_cubic_projection_after_stable_linear_audit=-5.1996126609
```

This rules out the simple explanation that adding `P J z3` fixes the
wrong-sign `b2`. It also rules out the same-order linear projection from
`b1 dy20/depsilon`. The remaining missing contribution must be in the mixed
third-order tensor contractions, not in the already-solved stable linear
block.

The corrected cubic path is not the source of the discrepancy. Its explicit
tensor split is

```text
cubic_tensor_mixed_e_y20_projection=1.21981165695
cubic_tensor_e3_projection=-2.16135269397
cubic_tensor_split_projection=-0.94154103702
cubic_tensor_split_to_corrected_mean_gap=-0.00153281924648
```

So `D2R[e,y20] + D3R[e,e,e]/6` reproduces the corrected path cubic projection.
The missing `-5.1996` contribution must enter through another scalar
Lyapunov-Schmidt contraction, not through the already-audited `C0` path.

However, this `b2 = -6.20267972571` value is now only a finite-window
no-intercept target. On the same reduced-branch points, allowing an intercept
gives

```text
intercept_augmented_landau_coefficients=
0.000263229485754,3.48469272652,23.8936445737
```

so the quadratic coefficient changes from `-6.2027` to `+23.8936`. The
branch-matching `b2_refined = -6.2839` should therefore not be promoted as a
true asymptotic tensor coefficient. The immediate next task is a smaller-
amplitude/intercept-stability reduced branch scan.
