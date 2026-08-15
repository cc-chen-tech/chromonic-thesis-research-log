# Chapter 5 Osmotic Offset Closure

## Question

The qN-only molecular quadratic term gives a pressure response but does not
produce an interior density/fraction root on the tested branch. A solvent,
counterion, or crowding reservoir can also contribute a phase-dependent grand
potential density.

## Term

Add to each phase:

```text
beta f_offset,alpha = omega_alpha.
```

This term is independent of aggregate length densities, so

```text
beta mu_l,offset = 0.
```

The pressure contribution follows from the same Legendre transform:

```text
beta Pi_offset =
  sum_l rho_l beta mu_l,offset - beta f_offset
  = - omega_alpha.
```

## Closure Role

For the tested equal-density branch:

```text
beta f_mol,N = k_N rho_molecule,N
              + 1/2 q_N rho_molecule,N^2
              + omega_N
```

Choose

```text
k_N = k_target - q_N rho_molecule,N
omega_N = 1/2 q_N rho_molecule,N^2.
```

Then the length-resolved chemical-potential residual remains closed and the
quadratic pressure signal is cancelled by the solvent/counterion osmotic
offset.

## Interpretation

This is the first thermodynamically consistent route in the scaffold that can
close both chemical-potential and pressure residuals without applying a
pressure-only patch outside the free energy.

It is still not a predictive binodal until `omega_alpha`, `k_alpha`, and
`q_alpha` are derived from a physical solvent, salt, counterion, or crowding
model rather than fitted to a single branch point.
