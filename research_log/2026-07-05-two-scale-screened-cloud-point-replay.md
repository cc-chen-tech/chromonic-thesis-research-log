# Two-Scale Screened Cloud-Point Replay

## Question

The two-scale screened map reconstructs the fitted effective reservoir
coordinate `z_eff` to `1e-7` scale. This replay asks whether that is enough to
preserve the actual cloud/shadow coexistence residuals when the predicted
`z_eff(lambda_D)` is converted back to:

```text
k_N = beta Delta J_eff,N(z_eff)
omega_N = omega_N(z_eff)
```

and evaluated in the low-order Chapter 5 cloud residual.

## Result

```text
unbounded_branch_converged = True
unbounded_branch_max_abs_residual = 3.80e-11
short_decay_length_nm = 1.3737
long_decay_length_nm = 10.7241
two_scale_max_z_error = 1.02e-7
replay_max_latent_coordinate_error = 1.02e-7
replay_max_abs_residual = 9.32e-10
replay_max_predicted_root_residual_increase = 8.94e-10
```

```text
d_rho          target z     predicted z   z error    replay residual  predicted k_N  predicted omega_N
4.56936668591 -0.00385306  -0.00385300   5.48e-8   5.06e-10         -0.00786998    0.00909863
4.95014724307  0.16522639   0.16522628   1.02e-7   9.32e-10         -0.00631309    0.00902605
5.33092780022  0.49101872   0.49101878   5.92e-8   5.45e-10         -0.00331318    0.00888621
5.71170835738  1.01312765   1.01312764   1.18e-8   1.04e-10          0.00149441    0.00866210
```

## Interpretation

The two-scale screened map is not merely an interpolation of `z_eff`. After
conversion through the one-latent reservoir coupling, it preserves the
cloud/shadow residuals below `1e-9` on the tested branch.

This gives the current strongest mechanism-level closure:

```text
lambda_D
  -> two screened channels
  -> z_eff(lambda_D)
  -> k_N, omega_N
  -> cloud/shadow pressure and low-order chemical-potential equality
```

## Boundary

The two screened channels are still fitted response channels. The next step is
not another replay, but an explicit free-energy assignment:

```text
short channel -> local stacking or effective-diameter term
long channel  -> counterion/osmotic/crowding term
```

Those assignments must reproduce the same `k_N` and `omega_N` derivatives
without fitting `z_eff` pointwise.
