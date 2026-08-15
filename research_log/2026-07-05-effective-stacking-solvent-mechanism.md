# Effective-Stacking / Solvent Mechanism Map

## Question

The state-dependent molecular-osmotic replay gives functions
`k_N(x)` and `omega_N(x)` of fractionation ratio. The next question is how to
interpret those functions in the physical language of the thesis: stacking
energy, solvent/counterion/crowding offsets, and pressure.

## Mapping

The molecular excess term used in the Chapter 5 phase-state residual is:

```text
F_mol,N = k_N(x) rho_m,N + 1/2 q_N rho_m,N^2
```

Because `k_N rho_m,N = k_N sum_l rho_l l`, it is equivalent to a nematic
phase effective stacking shift:

```text
beta Delta J_eff,N(x) = k_N(x)
Delta J_eff,N(x) = k_N(x) / beta
J_eff,N(x) = J + k_N(x) / beta
```

The offset term is:

```text
F_offset,N = omega_N(x)
Pi_offset,N = - omega_N(x)
```

This is a solvent/counterion/crowding grand-potential contribution: it changes
pressure without changing the length-resolved aggregate chemical potentials.

## Result

For the current branch replay:

```text
within_tolerance = True
max_abs_residual = 0.000256942459649
```

```text
d_rho          fractionation  Delta J_eff,N      J_eff,N       omega_N          Pi_offset,N
4.56936668591  1.00270600864 -0.00783450157537  1.39216549842  0.00916918857346 -0.00916918857346
4.95014724307  1.00501771136 -0.00651377320615  1.39348622679  0.0089806807871  -0.0089806807871
5.33092780022  1.00721839597 -0.00302695196966  1.39697304803  0.00881984534769 -0.00881984534769
5.71170835738  1.00899470273  0.00137353484471  1.40137353484  0.00870327091426 -0.00870327091426
```

## Interpretation

The missing Chapter 5 length-trend target can be restated as:

```text
fractionation_ratio increases:
  J_eff,N increases and crosses the base J
  omega_N decreases
  Pi_offset,N becomes less negative
```

This is a more specific mechanism constraint than the earlier correction
language. A candidate solvent, salt, counterion-release, crowding, or
effective-stacking model must explain why the nematic effective stacking shift
increases with fractionation while the solvent/grand-potential offset
decreases.

## Boundary

This is still an effective mechanism map, not a microscopic derivation. The
state variable `x` is read from the fixed-ODF branch rather than solved from a
full binodal. The next theoretical step is to derive `J_eff,N(x)` and
`omega_N(x)` from a concrete reservoir or screening model and then let density,
phase fraction, and ODFs relax self-consistently.
