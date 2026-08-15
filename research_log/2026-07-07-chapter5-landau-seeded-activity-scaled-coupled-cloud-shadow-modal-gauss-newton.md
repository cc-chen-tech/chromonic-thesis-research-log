# Chapter 5 Activity Scaled Coupled Cloud-Shadow/Modal Gauss-Newton Step

Date: 2026-07-07

## Purpose

The first unscaled coupled Gauss-Newton step reduced the largest residual, but
it allowed the cloud-shadow block to grow because the stationarity block was
much larger in raw units.  This diagnostic applies a block scaling before the
least-squares solve:

```text
cloud-shadow block / initial cloud-shadow max
modal block / max(initial modal max, 1e-6)
stationarity blocks / initial stationarity max
```

The goal is not to finish the binodal in one step.  The goal is to verify that
a scaled corrector can make balanced progress without destroying the
cloud-shadow constraints.

## Reproducible Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_scaled_coupled_cloud_shadow_modal_gauss_newton.py
```

## Output

```text
chapter5_landau_seeded_activity_scaled_coupled_cloud_shadow_modal_gauss_newton
step_kind=scaled_coupled_cloud_shadow_modal_gauss_newton_step
state_size=29
residual_size=42
jacobian_shape=42x29
cloud_shadow_scale=1.6370829627e-05
modal_scale=1e-06
stationarity_scale=7.0776893863
accepted=1
accepted_damping=0.03125
initial_scaled_max_abs_residual=1
accepted_scaled_max_abs_residual=0.968750002498
scaled_residual_reduction_factor=1.03225806185
initial_max_abs_residual=7.0776893863
accepted_max_abs_residual=6.85651161066
accepted_max_abs_cloud_shadow_residual=1.58355464066e-05
unscaled_accepted_max_abs_cloud_shadow_residual=1.80347199738
accepted_max_abs_modal_residual=1.03828057263e-12
accepted_max_abs_stationarity_residual=6.85651161066
next_problem=iterate_scaled_coupled_cloud_shadow_modal_newton
```

## Interpretation

The scaled step accepts a smaller damping (`0.03125`) than the unscaled
stationarity-driven step, but it keeps the cloud-shadow block controlled:
`1.58e-5` instead of the unscaled comparison value `1.80`.  The scaled max
residual drops from `1` to `0.96875`, and the raw max residual also drops from
`7.08` to `6.86`.

This is a more credible numerical path toward the Chapter 5 binodal/ODF
closure: use block-scaled residuals, iterate with damping, and monitor both
the scaled norm and the physical unscaled blocks.  It is still not a final
coexistence solution; it establishes the next solver architecture.
