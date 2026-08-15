# Chapter 6 Length-Dependent ODF Entropy

## Question

The previous Chapter 6 closure allowed a length distribution but forced every
length to share the same orientational distribution `f(Omega)`. The natural
bridge to Chapter 5 is the stronger closure with a separate `f_l(Omega)` for
each aggregate length.

## Closure

For length-resolved densities `rho_l` and ODFs `f_l(Omega)`, the implemented
ledger is

```text
F = F_len_mix + F_orient + F_excl

F_len_mix = sum_l rho_l (log rho_l - 1)
F_orient = sum_l rho_l int f_l(Omega) log f_l(Omega) dOmega
F_excl   = D sum_lm rho_l rho_m L_l L_m
           int int f_l(Omega) f_m(Omega') |sin gamma| dOmega dOmega'
```

If all `f_l` are the same ODF, this reduces to the common-ODF Chapter 6
polydisperse ledger:

```text
D <|sin gamma|>_f (sum_l rho_l L_l)^2
```

## Numerical Check

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

For `L = (1, 2, 4)` and `rho = (0.45, 0.25, 0.1)`, with longer aggregates more
ordered:

```text
length_dependent_odf
total_number_density=0.8
molecular_length_density=1.35
length_mixing=-1.73616056288
orientational_entropy=0.272556771065
excluded_volume=0.125992444448
total=-1.33761134736
```

The pair angular matrix is

```text
0.779847500808  0.762375017771  0.74446694632
0.762375017771  0.688894093852  0.611233612018
0.74446694632   0.611233612018  0.463821866376
```

The decreasing entries show the expected effect: pairs involving more ordered
long aggregates pay less excluded volume, while their orientational entropy is
accounted for separately.

## Boundary

This closes the Chapter 6 arbitrary-orientation entropy at the free-energy
ledger level for a prescribed set of `f_l`. It does not yet solve the
self-consistent `f_l` equations. The next step is to use the functional
derivative of this ledger to recover the Chapter 5 length-dependent Onsager
field equation, then connect it to the coexistence/binodal residual.
