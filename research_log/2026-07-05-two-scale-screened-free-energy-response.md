# Two-Scale Screened Free-Energy Response

## Question

The previous two-scale screened map showed that the effective reservoir
coordinate `z_eff(lambda_D)` can be fitted by two screened bases. That still
left an avoidable indirection:

```text
lambda_D -> z_eff -> stacking shift -> k_N, omega_N
```

For the Chapter 5 coexistence problem, the actual free-energy objects are the
nematic molecular excess coefficient `k_N` and the nematic osmotic offset
`omega_N`. This diagnostic asks whether the same two screened bases can replay
those two free-energy responses directly.

## Model

Using the two decay lengths already selected by the cloud-branch screened map,

```text
b_s(lambda_D) = exp(-a_s / lambda_D)
b_l(lambda_D) = exp(-a_l / lambda_D)
```

fit the two response channels independently:

```text
k_N(lambda_D)     = k_0     + k_s b_s(lambda_D)     + k_l b_l(lambda_D)
omega_N(lambda_D) = omega_0 + omega_s b_s(lambda_D) + omega_l b_l(lambda_D)
```

Then replay the low-order cloud/shadow residual using the predicted `k_N` and
`omega_N` directly, without reconstructing the latent reservoir coordinate.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter5_two_scale_screened_free_energy_response.py
```

Output summary:

```text
short_decay_length_nm=1.37369573512
long_decay_length_nm=10.7241363203
molecular_coefficients=0.00419916406282,-0.0112900762695,-0.00696414537084
osmotic_coefficients=0.00853602053886,0.000526289741419,0.000324635385886
max_molecular_excess_error=9.41062788459e-10
max_osmotic_offset_error=4.38678763454e-11
max_abs_residual=9.32152487289e-10
max_predicted_root_residual_increase=8.9418108349e-10
```

The direct two-channel free-energy response therefore preserves the same
cloud/shadow residual quality as the latent-coordinate replay. At this branch
resolution, the screened bases do not only parameterize an abstract reservoir
coordinate; they also directly parameterize the two free-energy functions
needed by the reduced coexistence closure.

## Boundary

This is still a fitted response, not a microscopic derivation. The next theory
step is to derive the signs and magnitudes of the short and long screened
channels from explicit solvent, counterion, excluded-diameter, or crowding
free-energy terms and then solve the cloud-point root with those coefficients
predicted rather than fitted.
