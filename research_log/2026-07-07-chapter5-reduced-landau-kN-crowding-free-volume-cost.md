# Chapter 5 reduced-Landau k_N crowding free-volume cost

## Purpose

The reduced-Landau Chapter 5 missing channel has now been converted from

```text
k_N l
```

to a molecular standard-state shift, then to an order-coupled Langmuir site
free energy. This note maps the remaining site parameter

```text
chi = 0.00143721498421
```

onto a crowding/free-volume control.

## Mechanism

Use a simple osmotic work model:

```text
chi = beta Pi_crowder * delta v_excl,per-order.
```

Here `delta v_excl,per-order` is the increase in binding-site excluded volume
per unit uniaxial order magnitude. Since the reduced-Landau binding law is

```text
ln K_alpha = ln K0 - chi S_alpha,
```

a positive `delta v_excl,per-order` means the nematic environment weakens
binding through a crowding free-volume cost.

## Diagnostic

Script:

```text
PYTHONPATH=src:. python scripts/check_chapter5_reduced_landau_kN_crowding_free_volume_cost.py
```

Output:

```text
chapter5_reduced_landau_kN_crowding_free_volume_cost
target_order_binding_penalty=0.00143721498421
order_parameter_gap=0.00498712718186
pressure,required_per_order,required_between_phases,feasible
0.025,0.0574885993685,0.000286702956557,True
0.1,0.0143721498421,7.16757391393e-05,True
0.25,0.00574885993685,2.86702956557e-05,True
1,0.00143721498421,7.16757391393e-06,True
mechanism_form=chi = beta_Pi_crowder * delta_excluded_volume_per_order
sign=nematic_binding_weakened_by_crowding_free_volume_cost
reconstructed_order_binding_penalty=0.00143721498421
order_binding_penalty_residual=0
site_free_energy_replay_preserved=True
```

## Interpretation

At this near-critical point the order gap is very small:

```text
S_N - S_I = 0.00498712718186.
```

Therefore even a weak crowding pressure can reproduce the required order
penalty with a small phase-to-phase excluded-volume difference. For example,
at

```text
beta Pi_crowder = 0.25
```

the required per-order excluded-volume cost is

```text
delta v_excl,per-order = 0.00574885993685,
```

and the actual isotropic-to-nematic difference is only

```text
delta v_excl,N-I = 2.86702956557e-05.
```

This keeps the reduced-Landau site-free-energy replay intact, including the
pressure-neutral molecular channel. The remaining physical question is no
longer whether crowding can supply the scale; it is whether chromonic stacking,
solvation, counterion binding, or crowder geometry gives the required sign:
ordered nematic environments must slightly increase the binding site's
excluded-volume cost, thereby weakening nematic binding.
