# Chapter 6 Counterion Bonus Assignment

## Question

The two-channel counterion closure supplies the missing molecular-channel
coefficient for the Chapter 6 cylinder root. This note checks whether the
extra counterion bonus can be treated as a reservoir/osmotic offset, or whether
it must remain a length-linear molecular free-energy term.

## Diagnostic

For a length-linear molecular contribution

```text
f_bonus = k_bonus sum_l l n_l,
```

the chemical potential and pressure contribution are

```text
mu_l = k_bonus l,
Pi_bonus = sum_l n_l mu_l - f_bonus = 0.
```

If the same free-energy density is instead assigned to a reservoir offset, the
length-resolved chemical potential is lost and the pressure shifts by `-f_bonus`.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter6_counterion_bonus_assignment.py
```

## Output

```text
chapter6_counterion_bonus_assignment
extra_order_bonus_coefficient=-0.0254161749719
extra_order_bonus_free_energy_density=-0.034311836212
molecular_assignment_pressure=0
reservoir_pressure_shift=0.034311836212
max_abs_chemical_potential_gap_if_reservoir=0.101664699887
reservoir_preserves_molecular_closure=False

length  density  molecular_mu      reservoir_mu  chemical_potential_gap
1       0.45     -0.0254161749719  0             -0.0254161749719
2       0.25     -0.0508323499437  0             -0.0508323499437
4       0.1      -0.101664699887   0             -0.101664699887
```

## Interpretation

The extra counterion/order bonus cannot be absorbed into a pressure-only
reservoir offset. Doing so would:

- remove the required length-linear chemical potential, with a maximum gap
  `0.1017` on the tested length grid;
- introduce a pressure shift `+0.0343`, even though the molecular assignment
  has zero pressure contribution.

## Consequence

The Chapter 6 counterion mechanism has a sharper thermodynamic assignment:

```text
release entropy + binding cost + occupancy bonus + extra order bonus
  -> length-linear molecular coefficient k_N
  -> mu_l correction proportional to l
  -> zero direct pressure contribution.
```

The remaining microscopic task is not just to find an energy scale; it must
derive a length-linear nematic molecular bonus, not a scalar reservoir pressure
offset.
