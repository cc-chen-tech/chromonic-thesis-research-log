# Unified Onsager/Maier-Saupe Competition Ledger

## Question

The thesis compares Onsager excluded volume and Maier-Saupe attraction as
separate mechanisms. The unified free energy already contains both terms:

```text
F = F_stack + F_mix + F_orient + F_excluded + F_meanfield.
```

This note extracts the fixed-ODF length-linear chemical-potential slopes from
the two competing terms:

```text
mu_l,excl = + 2 D L0^2 <|sin gamma|> rho_m l,
mu_l,MS   = - epsilon rho_m S^2 l.
```

The crossover is therefore:

```text
epsilon_c = 2 D L0^2 <|sin gamma|> / S^2.
```

## Command

```bash
PYTHONPATH=src python3 scripts/check_unified_onsager_maier_saupe_competition.py
```

## Output

```text
unified_onsager_maier_saupe_competition
critical_maier_saupe_strength=0.327046061891
order_parameter=0.60505795332
angular_excluded_volume_average=0.598649847611
molecular_density=1.2

epsilon         excluded_length_coeff  meanfield_length_coeff  net_length_coeff   dominant_term    length_trend
0               0.143675963427         -0                      0.143675963427     excluded_volume  long_aggregates_penalized
0.163523030945  0.143675963427         -0.0718379817134        0.0718379817134    excluded_volume  long_aggregates_penalized
0.327046061891  0.143675963427         -0.143675963427         0                  balanced         length_neutral
0.490569092836  0.143675963427         -0.21551394514         -0.0718379817134    maier_saupe      long_aggregates_favored
```

## Interpretation

The unified ledger now gives a direct mechanism map:

- Onsager excluded volume contributes a positive length-linear chemical
  potential slope and therefore penalizes longer aggregates.
- Maier-Saupe attraction contributes a negative length-linear slope and
  therefore favors longer aligned aggregates.
- At `epsilon_c ~= 0.327`, the two length slopes cancel for the tested ODF and
  density state.

This explains why the two thesis mechanisms can move the mean length in
opposite directions: they enter the same `mu_l` channel with opposite signs.

## Consequence

The unified model should not treat Maier-Saupe as an arbitrary correction for
the Chapter 5 binodal residual. Its sign is fixed by the free energy:

```text
excluded dominated -> long aggregates penalized,
Maier-Saupe dominated -> long aggregates favored.
```

The remaining physical theory must still include the solvent/counterion/
crowding channel needed by the current coexistence residual, but this ledger
now gives the baseline Onsager-vs-Maier-Saupe competition scale.
