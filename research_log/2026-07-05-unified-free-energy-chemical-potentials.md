# Unified Free-Energy Chemical Potentials

## Question

The unified Onsager/Maier-Saupe ledger is useful only if it can feed the same
coexistence interface as the Chapter 5 work. That requires length-resolved
chemical potentials and osmotic pressure, not only a total free energy.

## Fixed-ODF Derivative

For the first ledger:

```text
F / kT
  = beta J rho_a
  + sum_l rho_l (log rho_l - 1)
  + rho_a s_orient[f]
  + A[f] rho_m^2
  - 1/2 epsilon rho_m^2 S[f]^2
```

where:

```text
rho_a = sum_l rho_l
rho_m = sum_l l rho_l
A[f] = D L0^2 <|sin gamma|>_f
s_orient[f] = integral f log f
```

At fixed ODF `f`, the aggregate chemical potential is:

```text
mu_l
  = beta J
  + log rho_l
  + s_orient[f]
  + 2 A[f] rho_m l
  - epsilon rho_m S[f]^2 l.
```

The pressure from the Legendre transform is:

```text
Pi = sum_l rho_l mu_l - F
   = rho_a + A[f] rho_m^2 - 1/2 epsilon rho_m^2 S[f]^2.
```

## Meaning

The sign audit is now derivative-level:

```text
Onsager excluded volume:
  mu_l contribution = + 2 A rho_m l
  pressure contribution = + A rho_m^2

Maier-Saupe attraction:
  mu_l contribution = - epsilon rho_m S^2 l
  pressure contribution = - 1/2 epsilon rho_m^2 S^2
```

This confirms that a positive Maier-Saupe strength favors longer aligned
aggregates in the nematic phase. It therefore cannot be treated as equivalent
to the positive nematic length penalty required by the current low-order
Chapter 5 coexistence residual unless the full residual sign is checked.

## Boundary

These are fixed-ODF derivatives. The next step is to decide how much of the ODF
variation to include in the phase solve. The immediate conservative path is to
insert these `mu_l` and `Pi` values into the existing phase-state residual at
fixed branch ODFs, then compare the low-order residual signs before allowing
ODF relaxation inside the root.
