# Screened Free-Energy Mechanism Candidate Score

## Question

The mechanism ledger gives sign and salt-trend constraints, but a later
microscopic derivation needs a pass/fail interface. This step adds a candidate
score that compares any proposed two-channel screened free-energy model against
the Chapter 5 target ledger.

## Candidate Test

A candidate model is evaluated against:

```text
k_short     < 0
k_long      < 0
omega_short > 0
omega_long  > 0
d k_N / d I > 0
d omega_N / d I < 0
```

It also reports a maximum relative amplitude error over the four screened
amplitudes:

```text
k_short, k_long, omega_short, omega_long
```

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter5_two_scale_screened_free_energy_response.py
```

Output:

```text
candidate_name=calibrated_two_channel_model
candidate_passes_sign_ledger=True
candidate_passes_salt_trend_ledger=True
candidate_max_relative_amplitude_error=0
```

The regression test also constructs a deliberately wrong candidate with a
positive molecular short-channel amplitude. That candidate fails the sign
ledger and has relative amplitude error greater than one.

## Interpretation

This is a small but important change in how mechanisms will be judged. A
candidate solvent, counterion, crowding, stacking, or effective-diameter theory
is no longer accepted just because it can be qualitatively described. It must
pass the free-energy sign ledger and salt-trend ledger, and its screened
amplitudes can be compared quantitatively to the fitted target.

## Boundary

The calibrated two-channel model is still not a microscopic derivation. The
candidate score is the interface that a microscopic derivation must pass next.
