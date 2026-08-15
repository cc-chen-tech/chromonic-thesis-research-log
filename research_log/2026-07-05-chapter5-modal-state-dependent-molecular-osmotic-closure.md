# Chapter 5 Modal State-Dependent Molecular-Osmotic Closure

## Question

The full-grid branch already showed that a fitted state-dependent
molecular/osmotic closure can replay the pointwise closure targets along a
short Chapter 5 branch. The remaining check was whether this result survives
after removing the old full angular-grid branch dependency.

In other words:

```text
direct modal branch -> modal free-energy comparison
                    -> molecular/osmotic closure trends
                    -> state-dependent replay
```

should reproduce the old full-grid replay if the closure is a property of the
reduced thermodynamic model rather than a grid artifact.

## Method

Use the same branch segment and closure parameters:

```text
beta = 1
stacking_energy = 1.4
lmax = 12
d rho factors = 1.2, 1.3, 1.4, 1.5 times critical d rho
grid = 24 Gauss-Legendre orientation points
max modal degree = 8
aggregate density = 2.0
nematic fraction = 0.5
q_N = 0.004
control variable = fractionation_ratio
```

For both the modal and full-grid branches:

1. Build the single-phase free-energy comparison.
2. Compute the pointwise molecular/osmotic closure target.
3. Fit quadratic trends versus `fractionation_ratio`.
4. Replay the branch using only the fitted state functions.

The replay is tested at tolerance `6e-4`.

## Result

```text
modal_branch_converged = True
grid_branch_converged = True
modal_within_tolerance = True
grid_within_tolerance = True
modal_max_abs_residual = 0.000256947839383
grid_max_abs_residual = 0.000256942459649
max_abs_residual_difference = 5.38e-9
```

```text
d_rho          x_modal       x_grid        k_N modal        k_N grid         omega_N modal    omega_N grid     modal residual     grid residual
4.56936668591  1.00270600907 1.00270600864 -0.007834500452 -0.007834501575  0.009169188551  0.009169188573  0.000069091746  0.000069090637
4.95014724307  1.00501771268 1.00501771136 -0.006513777003 -0.006513773206  0.008980680916  0.008980680787  0.000224017122  0.000224013186
5.33092780022  1.00721839659 1.00721839597 -0.003026946517 -0.003026951970  0.008819845222  0.008819845348  0.000256947839  0.000256942460
5.71170835738  1.00899469307 1.00899470273  0.001373529824  0.001373534845  0.008703270810  0.008703270914  0.000102022463  0.000102019910
```

## Interpretation

The state-dependent molecular/osmotic replay is now backend-independent at the
tested precision. The direct modal branch reproduces the full-grid closure
trend and replay residuals, with only `1e-9` scale differences in the final
residuals.

This strengthens the current physical conclusion:

```text
q_N alone is insufficient,
but a coupled state-dependent k_N(x), omega_N(x) closure can replay the
coexistence residual over the tested branch.
```

The useful sign structure is unchanged:

```text
fractionation_ratio increases along the branch
k_N increases and crosses from negative to positive
omega_N decreases
```

That is consistent with an effective stacking, solvent, counterion, or crowding
coordinate that changes both the nematic molecular chemical-potential slope and
the pressure/grand-potential offset.

## Boundary

This still is not a predictive binodal. The state functions are fitted from the
branch rather than derived from an independent reservoir or solvent model, and
the density/fraction variables are not yet solved together with the latent
physical coordinate.

The next core-theory step is therefore:

```text
derive k_N(x) and omega_N(x) from a latent solvent/counterion/crowding variable,
then solve rho_I, rho_N, phi_N, and that latent variable in one coexistence root.
```
