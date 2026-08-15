# Chapter 6 Molecular-Channel Candidate Score

## Question

The molecular-channel scale target identified a plausible direction:
strengthen the length-linear molecular/effective-diameter channel while keeping
the pressure-only osmotic offset near the effective target. This note turns that
into an executable candidate score.

## Score

A candidate mechanism is compared against the Chapter 6 target

```text
molecular_response_scale = 12.7085876465
osmotic_offset_amplification = 1
```

with two checks:

```text
molecular relative error <= 0.02
osmotic amplification error <= 0.05
```

The test is intentionally cheap: it scores candidate mechanism parameters
against the already-solved molecular-channel calibration and does not rerun a
cloud/shadow root.

## Numerical Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

The candidate-score section reports

```text
candidate                         passes  molecular_scale  molecular_relative_error  osmotic_amplification  osmotic_amplification_error
molecular_only_effective_diameter True    12.7085876465    0                         1                       0
uniform_screened_multiplier       False   16.2890319824    0.28173424424             4.94022616684           3.94022616684
```

## Interpretation

This separates two previously conflated ideas:

```text
accepted shape:
    molecular/effective-diameter channel near 12.71x
    osmotic amplification near 1

rejected shape:
    uniform screened multiplier
    molecular scale too high and pressure-only osmotic offset far too high
```

So the next microscopic derivation should not try to make all screened
responses larger together. It should target a length-linear channel, such as
effective diameter, effective stacking, counterion release coupled to aggregate
length, or length-dependent screened excluded volume.

## Boundary

This score does not derive those microscopic coefficients. It provides a
falsification interface: any proposed Chapter 6 solvent/salt/counterion/crowding
mechanism should first report its molecular response scale and osmotic
amplification, then pass this score before being run through the expensive
cloud/shadow root.
