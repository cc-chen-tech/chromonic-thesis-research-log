# Chapter 6 Polydisperse Arbitrary-Orientation Entropy

## Question

Chapter 6 leaves the rigid-cylinder mixing entropy in an aligned-cylinder form.
The missing extension is a single free-energy ledger for a length distribution
and an arbitrary orientational distribution function.

## Closure

For a common apolar ODF `f(Omega)` and length-resolved number densities
`rho_l`, the implemented reduced closure is

```text
F = F_len_mix + F_orient + F_excl

F_len_mix = sum_l rho_l (log rho_l - 1)
F_orient = (sum_l rho_l) int f(Omega) log f(Omega) dOmega
F_excl   = D <|sin gamma|>_f (sum_l rho_l L_l)^2
```

where

```text
<|sin gamma|>_f = int int f(Omega) f(Omega') |sin gamma| dOmega dOmega'
```

This matches the existing monodisperse cylinder ledger because the pair
excluded-volume term is

```text
0.5 rho^2 [2 L^2 D <|sin gamma|>] = D <|sin gamma|> (rho L)^2
```

## Numerical Check

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

Output:

```text
case       angular_average  length_mixing   orientational_entropy  excluded_volume  total
isotropic  0.785397703618  -1.73616056288  0                     0.143138731484   -1.59302183139
ordered    0.598650018874  -1.73616056288  0.677845821559        0.10910396594    -0.949210775379
```

The ordered ODF lowers the excluded-volume contribution but pays positive
orientational entropy. This is the explicit arbitrary-orientation tradeoff
missing from the aligned-cylinder entropy.

## Boundary

This is still a common-ODF closure: all lengths share the same orientational
distribution. The next refinement is the full length-dependent ODF version
`f_l(Omega)`, which would replace

```text
<|sin gamma|>_f (sum_l rho_l L_l)^2
```

by the full pair sum

```text
sum_lm rho_l rho_m L_l L_m int int f_l f_m |sin gamma|
```

and is the natural bridge back to the Chapter 5 Onsager coexistence system.
