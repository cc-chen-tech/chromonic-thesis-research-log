# Chapter 6 Orientation-Limit Ledger

## Question

Chapter 6 originally derived a rigid-cylinder mixing entropy for aligned
cylinders. The arbitrary-orientation extension should reduce to the aligned
limit when the ODF is sharply peaked and recover the isotropic Onsager average
when the ODF is uniform.

This note audits that connection with:

```text
f_kappa(mu) proportional to exp(kappa P2(mu)).
```

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter6_orientation_limit_ledger.py
```

## Output

```text
chapter6_orientation_limit_ledger
limit_statement=isotropic pi/4 to aligned zero
isotropic_pi_over_four_error=3.72952239536e-07
aligned_excluded_volume_ratio=0.0726430989277
excluded_volume_monotone_decreasing=True
orientational_entropy_monotone_increasing=True

kappa  S                  angular_average  orientation_excluded_volume  excluded_free_energy  orient_entropy_per_particle
0      1.49012746586e-15  0.785397790445   2.8274320456                 2.38918007853         2.22044604925e-16
4      0.711563068138     0.521429586652   1.87714651195                1.58618880259         1.21579525875
16     0.936035783397     0.255996466415   0.921587279093               0.778741250833        2.82572272538
320    0.996871727263     0.0570537564814  0.205393523333               0.173557527216        5.86484162211
```

## Interpretation

The arbitrary-orientation cylinder entropy now has an explicit limit ledger:

- the isotropic angular average matches `pi/4` to `3.7e-7`;
- increasing orientational order reduces the excluded-volume term
  monotonically;
- the same ordering increases the orientational entropy penalty
  monotonically;
- the strongly aligned point has only `7.3%` of the isotropic excluded-volume
  scale, approaching the parallel-cylinder limit.

This is the missing bridge between the aligned-cylinder Chapter 6 formula and
the ODF-averaged Onsager form.

## Consequence

The Chapter 6 arbitrary-orientation entropy should be treated as:

```text
F = F_length_mix + F_orient[f] + F_excluded[f]
```

where `F_excluded[f]` tends toward the aligned-cylinder limit as `f` sharpens.
The aligned formula is therefore a limit of the ODF theory, not a separate
replacement for it.
