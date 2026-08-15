# Unified Salt-Screened Effective-Diameter Response

## Question

Can salt enter the unified Onsager/Maier-Saupe free energy through a physical
effective-diameter channel rather than as a fitted reservoir coordinate?

Use the fixed-ODF unified ledger and let the Onsager diameter be

```text
D_eff(lambda_D) = D_hard + D_screen exp(-a / lambda_D).
```

Shorter `lambda_D` represents higher salt. This channel should reduce the
electrostatic part of the excluded-volume diameter as salt increases.

## Command

```bash
PYTHONPATH=src python3 scripts/check_unified_salt_screened_effective_diameter_response.py
```

## Output

```text
unified_salt_screened_effective_diameter_response
screening_model=D_eff(lambda)=D_hard + D_screen exp(-a/lambda)
hard_core_diameter=0.08
screened_diameter_amplitude=0.04
screening_decay_length_nm=2
salt_trend=increasing_salt_reduces_excluded_penalty
all_excluded_responses_positive=True
can_supply_negative_molecular_channel=False

screening_length_nm  salt_rank              effective_diameter  excluded_length_coeff  excluded_pressure  osmotic_pressure
9.61                 low_salt_long_debye    0.112484495334      0.161613182376         0.0969679094259    0.796967909426
3.04                 intermediate_salt      0.10071762355       0.144707015976         0.0868242095854    0.786824209585
0.961                high_salt_short_debye  0.0849913878705     0.122112195353         0.0732673172116    0.773267317212
```

## Interpretation

The screened effective-diameter channel is thermodynamically consistent:

- increasing salt decreases `lambda_D`;
- decreasing `lambda_D` decreases `D_eff`;
- decreasing `D_eff` lowers the Onsager excluded-volume pressure;
- the same change lowers the positive length-linear chemical-potential slope
  `2 D_eff L0^2 <|sin gamma|> rho_m`.

This gives a concrete physical route for salt to weaken Onsager repulsion and
move the pressure part of the free-energy ledger.

## Limitation

The sign is not enough to solve the remaining Chapter 5/6 mechanism target.
This channel remains an excluded-volume contribution, so its length-linear
chemical-potential slope is still positive. It cannot by itself supply the
negative molecular/effective-stacking channel required by the Chapter 6
counterion target or the Chapter 5 screened free-energy mechanism ledger.

Therefore the current mechanism split is:

```text
screened D_eff       -> positive pressure/excluded-volume response,
counterion/stacking  -> needed negative molecular length channel.
```

## Consequence

The next solvent/salt/counterion closure should not try to explain all fitted
screened amplitudes with `D_eff(lambda_D)` alone. Use this term for the
positive osmotic/excluded-volume response, then couple it to either a
counterion-release or effective-stacking term for the negative molecular
channel.
