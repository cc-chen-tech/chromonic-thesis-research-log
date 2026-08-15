# Unified Counterion Molecular Channel

## Question

The screened effective-diameter diagnostic showed that salt can reduce the
positive Onsager excluded-volume penalty, but cannot supply the missing
negative molecular length channel.  The Chapter 6 counterion ledger already
identified a pressure-neutral length-linear bonus.  This note inserts that
same mechanism into the unified free-energy interface.

## Free-Energy Form

Use a counterion/order contribution

```text
f_c = k_c sum_l l rho_l = k_c rho_m.
```

Then

```text
mu_l,c = k_c l,
Pi_c = sum_l rho_l mu_l,c - f_c = 0.
```

So this term can lower the chemical potential of longer aggregates without
directly shifting osmotic pressure.

## Command

```bash
PYTHONPATH=src python3 scripts/check_unified_counterion_molecular_channel.py
```

## Output

```text
unified_counterion_molecular_channel
channel_form=f_counterion = k_c sum_l l rho_l
counterion_molecular_coefficient=-0.0921303655465
molecular_density=1.35
counterion_free_energy_density=-0.124375993488
counterion_pressure=1.38777878078e-17
baseline_osmotic_pressure=0.909103934727
corrected_osmotic_pressure=0.909103934727
reservoir_assignment_pressure_shift=0.124375993488
max_abs_chemical_potential_gap_if_reservoir=0.368521462186
reservoir_assignment_preserves_channel=False
supplies_negative_molecular_channel=True

length  density  counterion_mu       corrected_mu   reservoir_mu  reservoir_gap
1       0.45     -0.0921303655465    1.51830467404  0             -0.0921303655465
2       0.25     -0.184260731093     1.00002310245  0             -0.184260731093
4       0.1      -0.368521462186     0.222742557189 0             -0.368521462186
```

## Interpretation

This is the missing counterpart to the screened effective-diameter result:

```text
screened D_eff channel:
  lowers positive excluded-volume pressure and positive length penalty

counterion molecular channel:
  supplies negative length-linear chemical-potential slope
  leaves direct pressure contribution at zero
```

The pressure neutrality is not an assumption; it follows from Euler
homogeneity of `f_c = k_c rho_m`.

## Assignment Constraint

The same free-energy density cannot be reassigned as a reservoir offset.  That
would remove the length-resolved chemical-potential correction and introduce a
spurious pressure shift:

```text
max |Delta mu_l| = 0.3685,
Delta Pi_reservoir = 0.1244.
```

Thus the unified solvent/salt/counterion closure should keep this contribution
as a molecular/effective-stacking term and add any separate osmotic reservoir
term explicitly.

## Consequence

The unified mechanism map now has two complementary physical channels:

```text
F_unified =
    F_stack
  + F_mix
  + F_orient
  + F_excluded[D_eff(lambda_D)]
  + F_meanfield
  + k_c(c_s, theta, S) rho_m
  + omega_reservoir(c_s, rho, S).
```

The next theory step is to derive `k_c(c_s, theta, S)` from the explicit
two-channel counterion binding law rather than inserting the calibrated
coefficient directly.
